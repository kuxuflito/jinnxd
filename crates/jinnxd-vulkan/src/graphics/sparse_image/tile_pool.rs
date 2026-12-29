//! Device-local memory handed out in runs of consecutive tiles of a
//! sparse-resident image's sparse block size, every one reading zero.
use crate::{
    Device, Error, Queue, Result,
    allocation_policy::MemoryPolicy,
    device_memory::MemoryBlock,
    mapped_memory::Growth,
    resources::{Commands, Fence, FencePurpose, complete_before_drop},
};
use ash::vk;
use std::{
    ops::Range,
    sync::{Arc, Mutex},
};

/// Tiles in one chunk of device memory: 64 MiB of 64 KiB tiles, keeping the device's live
/// count of `VkDeviceMemory` allocations small on every queue submission.
const CHUNK_TILES: u32 = 1024;
/// Free tiles a heap keeps before it frees chunks whose tiles are all free:
/// one chunk. The end of a game frees that chunk too.
const KEPT_FREE_TILES: usize = CHUNK_TILES as usize;
/// Words of a chunk's free tile bits.
const CHUNK_WORDS: usize = CHUNK_TILES as usize / u64::BITS as usize;

/// Consecutive tiles of one chunk: their ids, and where their memory lies.
pub(super) struct Run {
    pub(super) tiles: Range<u32>,
    pub(super) memory: vk::DeviceMemory,
    pub(super) offset: u64,
}

/// Chunks of device memory split into tiles, handed out in runs of
/// consecutive tiles of one chunk, so that one bind can name several. Every
/// tile handed out reads zero, so binding it in place of an unbound tile
/// changes nothing a reader sees, whatever submissions are in flight. A tile
/// returns to the pool once no image binds it, its unbind possibly still
/// queued; once no unbind is in flight, a chunk whose tiles are all free can
/// be freed: a heap frees such chunks while it has more free tiles than
/// [`KEPT_FREE_TILES`] besides, and every such chunk when a game ends.
pub(crate) struct TilePool {
    device: Arc<Device>,
    /// Chooses each chunk's memory type, so that chunks past an integrated
    /// GPU's cap on device-local memory take memory outside it.
    policy: MemoryPolicy,
    // Images return their tiles from whichever thread drops them, while the
    // render thread allocates; the lock is otherwise uncontended. It is not
    // held across a submission, whose command buffer rental can drop images.
    state: Mutex<PoolState>,
}
struct PoolState {
    heaps: Vec<TileHeap>,
    /// The last zero fill, which the chunks outlive. Its fence also covers
    /// every earlier fill, submitted to the same queue before it.
    fill: Option<Arc<Fence>>,
}
/// The tiles of the images of one set of allowed memory types and one tile
/// size. Each chunk takes its own memory type of the set: Vulkan lets each
/// sparse bind name memory of any type the image allows.
struct TileHeap {
    memory_types: u32,
    tile_bytes: u64,
    /// The chunks, by the first tile id of each over [`CHUNK_TILES`]; a
    /// freed chunk leaves its place empty for the next.
    chunks: Vec<Option<Chunk>>,
    /// The tiles of all chunks that read zero.
    free_tiles: usize,
    /// Runs of destroyed images, holding their data until a fill zeroes
    /// them.
    written: Vec<Range<u32>>,
    /// Total tiles across all ranges in `written`.
    written_tiles: usize,
}
/// One allocation of tiles, with a buffer over all of it for zero fills.
struct Chunk {
    buffer: vk::Buffer,
    memory: MemoryBlock,
    /// The tiles that read zero and that no image binds.
    free: FreeTiles,
    /// The length of the longest run of `free`.
    longest: u32,
}
/// One bit per tile of a chunk, set while the tile is free.
struct FreeTiles([u64; CHUNK_WORDS]);
impl TilePool {
    pub(crate) fn new(device: Arc<Device>, policy: MemoryPolicy) -> Self {
        Self {
            device,
            policy,
            state: Mutex::new(PoolState {
                heaps: Vec::new(),
                fill: None,
            }),
        }
    }
    pub(crate) fn device(&self) -> &Arc<Device> {
        &self.device
    }
    pub(super) fn policy(&self) -> MemoryPolicy {
        self.policy
    }
    /// The heap of tiles of `tile_bytes` in the memory types of
    /// `memory_types`.
    pub(super) fn heap(&self, memory_types: u32, tile_bytes: u64) -> usize {
        let heaps = &mut self.state.lock().unwrap().heaps;
        if let Some(index) = heaps
            .iter()
            .position(|heap| heap.memory_types == memory_types && heap.tile_bytes == tile_bytes)
        {
            return index;
        }
        heaps.push(TileHeap {
            memory_types,
            tile_bytes,
            chunks: Vec::new(),
            free_tiles: 0,
            written: Vec::new(),
            written_tiles: 0,
        });
        heaps.len() - 1
    }
    /// A run of `heap` that reads zero, of whole rows of `row` tiles, at
    /// most `wanted` tiles and at most a chunk; a row longer than a chunk
    /// counts as a chunk. It is the first free run that holds `wanted`
    /// tiles or a whole chunk, and otherwise the longest free run, cut to
    /// whole rows; what the rows leave of the run stays free. When no free
    /// run holds a row, the heap zeroes the runs of destroyed images or adds
    /// a chunk, in a fill on `queue`, the render queue, that the next sparse
    /// bind waits for, rather than split the row over shorter runs. When the
    /// device or host has no memory for a chunk, the run is any free run,
    /// cut to `wanted` tiles, which may end inside a row; the error returns
    /// only when no tile is free.
    pub(super) fn allocate(
        &self,
        heap: usize,
        queue: &Queue,
        wanted: u32,
        row: u32,
    ) -> Result<Run> {
        let wanted = wanted.max(1);
        let mut row = row.clamp(1, wanted.min(CHUNK_TILES));
        loop {
            if let Some(run) = self.state.lock().unwrap().heaps[heap].take(wanted, row) {
                return Ok(run);
            }
            // Zeroes the written runs, or adds a chunk, which holds a row.
            match self.refill(heap, queue) {
                Ok(()) => {}
                // The free runs do not change between the failed take and
                // the retry, so a retry run is shorter than a row.
                Err(error) if super::out_of_memory(&error) && row > 1 => row = 1,
                Err(error) => return Err(error),
            }
        }
    }
    /// Returns runs of `heap` that read zero and that no image binds any
    /// more.
    pub(super) fn free(&self, heap: usize, runs: impl IntoIterator<Item = Range<u32>>) {
        let heap = &mut self.state.lock().unwrap().heaps[heap];
        for run in runs {
            heap.give_back(run);
        }
    }
    /// Returns runs of `heap` whose image is destroyed; they hold its data.
    pub(super) fn free_written(&self, heap: usize, runs: impl IntoIterator<Item = Range<u32>>) {
        let heap = &mut self.state.lock().unwrap().heaps[heap];
        for run in runs {
            heap.written_tiles += run.len();
            heap.written.push(run);
        }
    }
    /// Zeroes the written runs of `heap` into its free tiles, or adds a
    /// zeroed chunk when it has none.
    #[cold]
    fn refill(&self, heap: usize, queue: &Queue) -> Result<()> {
        let (written, fills, memory_types, tile_bytes) = {
            let state = &mut *self.state.lock().unwrap();
            let heap = &mut state.heaps[heap];
            let written = std::mem::take(&mut heap.written);
            heap.written_tiles = 0;
            let fills: Vec<_> = written
                .iter()
                .map(|run| {
                    // A written run's chunk is allocated.
                    let chunk = heap.chunks[(run.start / CHUNK_TILES) as usize]
                        .as_ref()
                        .unwrap();
                    (
                        chunk.buffer,
                        u64::from(run.start % CHUNK_TILES) * heap.tile_bytes,
                        u64::from(run.len() as u32) * heap.tile_bytes,
                    )
                })
                .collect();
            (written, fills, heap.memory_types, heap.tile_bytes)
        };
        if written.is_empty() {
            return self.grow(heap, queue, memory_types, tile_bytes);
        }
        match zero_fill(queue, &fills) {
            Ok(fence) => {
                let state = &mut *self.state.lock().unwrap();
                for run in written {
                    state.heaps[heap].give_back(run);
                }
                state.fill = Some(fence);
                Ok(())
            }
            Err(error) => {
                self.free_written(heap, written);
                Err(error)
            }
        }
    }
    /// Adds a chunk to `heap`, zeroed before any bind names it, in the
    /// first empty place, of the memory type of `memory_types` that the
    /// policy chooses for its size.
    fn grow(&self, heap: usize, queue: &Queue, memory_types: u32, tile_bytes: u64) -> Result<()> {
        let place = {
            let heap = &mut self.state.lock().unwrap().heaps[heap];
            let place = heap
                .chunks
                .iter()
                .position(Option::is_none)
                .unwrap_or(heap.chunks.len());
            u32::try_from(place)
                .ok()
                .and_then(|place| place.checked_mul(CHUNK_TILES))
                .ok_or(Error::Unsupported("sparse tile pool size"))?;
            place
        };
        let chunk_bytes = tile_bytes * u64::from(CHUNK_TILES);
        let memory_type = self.policy.select(
            &self.device,
            vk::MemoryRequirements {
                size: chunk_bytes,
                alignment: tile_bytes,
                memory_type_bits: memory_types,
            },
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let chunk = Chunk::new(&self.device, memory_type, chunk_bytes)?;
        let fence = zero_fill(queue, &[(chunk.buffer, 0, chunk_bytes)])?;
        let state = &mut *self.state.lock().unwrap();
        state.fill = Some(fence);
        let heap = &mut state.heaps[heap];
        if place == heap.chunks.len() {
            heap.chunks.push(None);
        }
        heap.chunks[place] = Some(chunk);
        heap.free_tiles += CHUNK_TILES as usize;
        Ok(())
    }
    /// Frees the chunks of `heap` that no image binds while it keeps more than
    /// [`KEPT_FREE_TILES`] idle tiles besides, once no zero fill is in flight.
    /// The caller has no unbind in flight, so only a fill can use an unbound tile.
    #[cold]
    pub(super) fn trim(&self, heap: usize) -> Result<()> {
        let dropped = {
            let state = &mut *self.state.lock().unwrap();
            let target = &state.heaps[heap];
            if target.free_tiles + target.written_tiles < KEPT_FREE_TILES + CHUNK_TILES as usize {
                return Ok(());
            }
            if let Some(fill) = &state.fill
                && !fill.ready()?
            {
                return Ok(());
            }
            state.heaps[heap].take_unused_chunks(KEPT_FREE_TILES)
        };
        drop(dropped);
        Ok(())
    }

    /// Frees unused chunks across every heap of this pool, once no zero fill is
    /// in flight. The caller has no sparse bind or unbind in flight.
    pub(crate) fn trim_all(&self) -> Result<()> {
        let dropped = {
            let state = &mut *self.state.lock().unwrap();
            let any_trim = state.heaps.iter().any(|heap| {
                heap.free_tiles + heap.written_tiles >= KEPT_FREE_TILES + CHUNK_TILES as usize
            });
            if !any_trim {
                return Ok(());
            }
            if let Some(fill) = &state.fill
                && !fill.ready()?
            {
                return Ok(());
            }
            let mut dropped = Vec::new();
            for heap in &mut state.heaps {
                if heap.free_tiles + heap.written_tiles >= KEPT_FREE_TILES + CHUNK_TILES as usize {
                    dropped.extend(heap.take_unused_chunks(KEPT_FREE_TILES));
                }
            }
            dropped
        };
        drop(dropped);
        Ok(())
    }

    /// Frees every chunk that no image binds, once the last zero fill completes. The render
    /// thread, which alone submits fills, calls it with no sparse bind or unbind in flight.
    pub(crate) fn release_unused_chunks(&self) -> Result<()> {
        let fill = self.state.lock().unwrap().fill.clone();
        if let Some(fill) = fill {
            fill.wait()?;
        }
        let dropped: Vec<_> = self
            .state
            .lock()
            .unwrap()
            .heaps
            .iter_mut()
            .flat_map(|heap| heap.take_unused_chunks(0))
            .collect();
        drop(dropped);
        Ok(())
    }
}
impl TileHeap {
    /// Removes chunks whose tiles are all either free or waiting in `written`,
    /// keeping at least `kept` idle tiles in the heap.
    fn take_unused_chunks(&mut self, kept: usize) -> Vec<Chunk> {
        let mut written_per_chunk = vec![0u32; self.chunks.len()];
        for run in &self.written {
            written_per_chunk[(run.start / CHUNK_TILES) as usize] += run.len() as u32;
        }
        let mut dropped = Vec::new();
        for (index, place) in self.chunks.iter_mut().enumerate().rev() {
            if self.free_tiles + self.written_tiles < kept + CHUNK_TILES as usize {
                break;
            }
            let written = written_per_chunk[index];
            let Some(free_count) = place.as_ref().map(|chunk| chunk.free.count()) else {
                continue;
            };
            if free_count + written == CHUNK_TILES {
                // No bind, unbind or fill names its tiles.
                if let Some(chunk) = place.take() {
                    dropped.push(chunk);
                }
                self.free_tiles -= free_count as usize;
                self.written_tiles -= written as usize;
            }
        }
        if !dropped.is_empty() && !self.written.is_empty() {
            let chunks = &self.chunks;
            self.written
                .retain(|run| chunks[(run.start / CHUNK_TILES) as usize].is_some());
        }
        dropped
    }
    /// Takes whole rows of `row` tiles, at most `wanted` tiles, from the
    /// first free run that holds `wanted` tiles or a chunk, or else from the
    /// longest free run; none when no free run holds a row. Only the chosen
    /// chunk's runs are scanned.
    fn take(&mut self, wanted: u32, row: u32) -> Option<Run> {
        let whole = wanted.min(CHUNK_TILES);
        let mut chosen: Option<(usize, u32)> = None;
        for (place, chunk) in self.chunks.iter().enumerate() {
            let Some(chunk) = chunk else {
                continue;
            };
            if chunk.longest >= whole {
                chosen = Some((place, chunk.longest));
                break;
            }
            if chunk.longest >= row && chosen.is_none_or(|(_, longest)| chunk.longest > longest) {
                chosen = Some((place, chunk.longest));
            }
        }
        let (place, longest) = chosen?;
        // Just found.
        let chunk = self.chunks[place].as_mut().unwrap();
        let run = chunk
            .free
            .runs()
            .find(|run| run.len() as u32 >= whole.min(longest))
            .unwrap();
        let length = wanted.min(run.len() as u32) / row * row;
        let tiles = run.start..run.start + length;
        chunk.take(tiles.clone());
        self.free_tiles -= tiles.len();
        let first = place as u32 * CHUNK_TILES;
        Some(Run {
            offset: u64::from(tiles.start) * self.tile_bytes,
            tiles: first + tiles.start..first + tiles.end,
            memory: chunk.memory.memory,
        })
    }
    /// Marks the tiles of `run`, which read zero, free.
    fn give_back(&mut self, run: Range<u32>) {
        let first = run.start / CHUNK_TILES * CHUNK_TILES;
        // A run handed out lies in one allocated chunk.
        let chunk = self.chunks[(first / CHUNK_TILES) as usize]
            .as_mut()
            .unwrap();
        self.free_tiles += run.len();
        chunk.give_back(run.start - first..run.end - first);
    }
}
impl Drop for TilePool {
    fn drop(&mut self) {
        if let Some(fill) = &self.state.get_mut().unwrap().fill {
            complete_before_drop(|| fill.wait());
        }
    }
}

impl Chunk {
    /// `bytes` of `memory_type`, with a transfer buffer bound over them.
    /// Fails when a buffer cannot use that memory type.
    fn new(device: &Arc<Device>, memory_type: u32, bytes: u64) -> Result<Self> {
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(bytes)
            .memory_type_index(memory_type);
        let memory = MemoryBlock::new(device.clone(), &info, false, Growth::Required)?;
        // SAFETY: A plain transfer buffer of this device; the chunk owns it.
        let buffer = unsafe {
            device.raw.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(bytes)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }?;
        let chunk = Self {
            buffer,
            memory,
            free: FreeTiles([u64::MAX; CHUNK_WORDS]),
            longest: CHUNK_TILES,
        };
        // SAFETY: `buffer` is live and unbound.
        let requirements = unsafe { device.raw.get_buffer_memory_requirements(buffer) };
        if requirements.memory_type_bits & (1 << memory_type) == 0 || requirements.size > bytes {
            return Err(Error::Unsupported(
                "sparse tile memory that a transfer buffer cannot use",
            ));
        }
        // SAFETY: The memory has the buffer's type and size at offset zero,
        // which meets any alignment; both live as long as the chunk.
        unsafe {
            device
                .raw
                .bind_buffer_memory(buffer, chunk.memory.memory, 0)?;
        }
        Ok(chunk)
    }
}
impl Chunk {
    fn take(&mut self, tiles: Range<u32>) {
        self.free.mark_taken(tiles);
        self.longest = self.free.longest();
    }
    fn give_back(&mut self, tiles: Range<u32>) {
        self.free.mark_free(tiles);
        self.longest = self.free.longest();
    }
}
impl Drop for Chunk {
    fn drop(&mut self) {
        // SAFETY: The pool waits for its last fill before dropping chunks,
        // and only fills use the buffer.
        unsafe { self.memory.device.raw.destroy_buffer(self.buffer, None) };
    }
}

/// Fills each buffer range of `fills`, an offset and a size, with zeros, in
/// a submission on the render `queue` that the next sparse bind waits for.
fn zero_fill(queue: &Queue, fills: &[(vk::Buffer, u64, u64)]) -> Result<Arc<Fence>> {
    let device = queue.device();
    let commands = Commands::new(queue, 1)?;
    let command = commands.buffers[0];
    // SAFETY: The lease is fresh and recorded on this thread only. Each fill
    // lies inside a live chunk buffer, which the pool keeps until the
    // returned fence completes.
    unsafe {
        device.raw.begin_command_buffer(
            command,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        for &(buffer, offset, bytes) in fills {
            device
                .raw
                .cmd_fill_buffer(command, buffer, offset, bytes, 0);
        }
        device.raw.end_command_buffer(command)?;
    }
    let fence = Arc::new(Fence::pooled(queue, FencePurpose::Upload)?);
    queue.submit_in_bind_order(command, fence.clone())?;
    commands.submitted(fence.clone());
    // SAFETY: The submission installed its fence in the leased slot, and the
    // commands retain nothing; the pool retires the slot after the fence.
    unsafe { commands.into_lease().return_submitted() };
    Ok(fence)
}

impl FreeTiles {
    fn mark_free(&mut self, tiles: Range<u32>) {
        self.flip(tiles, 0);
    }
    fn mark_taken(&mut self, tiles: Range<u32>) {
        self.flip(tiles, 1);
    }
    /// Flips the bits of `tiles`, each of which is `before`.
    fn flip(&mut self, tiles: Range<u32>, before: u64) {
        for tile in tiles {
            let (word, bit) = (tile / u64::BITS, tile % u64::BITS);
            let word = &mut self.0[word as usize];
            debug_assert_eq!(*word >> bit & 1, before, "tile freed or taken twice");
            *word ^= 1 << bit;
        }
    }
    fn count(&self) -> u32 {
        self.0.iter().map(|word| word.count_ones()).sum()
    }
    fn longest(&self) -> u32 {
        self.runs().map(|run| run.len() as u32).max().unwrap_or(0)
    }
    /// The maximal runs of free tiles, in tile order.
    fn runs(&self) -> impl Iterator<Item = Range<u32>> + '_ {
        let mut next = 0;
        std::iter::from_fn(move || {
            let start = self.first(next, |word| word)?;
            let end = self.first(start, |word| !word).unwrap_or(CHUNK_TILES);
            next = end;
            Some(start..end)
        })
    }
    /// The first tile from `from` on whose bit `word` sets, given each word
    /// of bits.
    fn first(&self, from: u32, word: impl Fn(u64) -> u64) -> Option<u32> {
        let mut index = (from / u64::BITS) as usize;
        let mut bits = word(*self.0.get(index)?) & (u64::MAX << (from % u64::BITS));
        while bits == 0 {
            index += 1;
            bits = word(*self.0.get(index)?);
        }
        Some(index as u32 * u64::BITS + bits.trailing_zeros())
    }
}
