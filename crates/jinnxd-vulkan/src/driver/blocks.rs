//! The pushed block of a host driver program and the stage blocks it names
//! ([`jinnxd_shader::blocks`]). The recorder thread keeps the pushed block of each bind point.
//! Each draw or dispatch carries what changed: the support bytes, the words of the stages whose
//! bindings changed, and the pushed values. The recorder thread turns the words that differ from
//! the stage's last block into device addresses, keeps the buffers they name for the open part,
//! and writes the stage's block into its block ring.
use super::{BufferIndex, BufferTable, DriverRange, Parts, Recorder};
use crate::{
    Error, Result,
    gal::BufferAccess,
    graphics::{MemoryAllocationDomain, NativeBuffer},
};
use jinnxd_shader::blocks::{
    BLOCK_WORD_BYTES, PUSHED_STAGES, PUSHED_WORDS, PushedBlock, pushed_words_entry,
};
use smallvec::SmallVec;
use std::{collections::VecDeque, sync::Arc};

const _: () = assert!(BLOCK_WORD_BYTES as usize == size_of::<u64>());

/// The index of the graphics and the compute bind point's pushed block.
pub(super) const GRAPHICS_POINT: usize = 0;
pub(super) const COMPUTE_POINT: usize = 1;
/// The bytes of one ring chunk.
const CHUNK_BYTES: u64 = 1 << 16;

/// One word of a stage block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DriverWord {
    /// The device address of byte `offset` of buffer `buffer`.
    Address { buffer: BufferIndex, offset: u64 },
    /// A value: a handle, or an address the executor knows.
    Value(u64),
}
impl DriverWord {
    /// The address of the start of `range`.
    pub fn address(range: DriverRange) -> Self {
        Self::Address {
            buffer: range.buffer,
            offset: range.offset,
        }
    }
}

/// The values a draw or dispatch pushes beside its addresses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PushedValues {
    pub point_size: u32,
    pub alpha_test_value: u32,
    pub flags: u32,
}

/// What changes in a bind point's pushed block at a draw or dispatch, as the executor names it.
/// The draw's words hold the support word first, when it changes, then the words of each changed
/// stage in stage order.
#[derive(Clone, Copy, Debug, Default)]
pub struct DriverPushed {
    /// The words start with the address of new support bytes.
    pub support: bool,
    /// The changed stages, one bit each by stage index; the others keep their blocks.
    pub stages: u8,
    /// The number of words of each changed stage; zero names no block.
    pub stage_words: [u16; PUSHED_STAGES],
    pub values: PushedValues,
}
impl DriverPushed {
    /// Stage `stage` changes to a block of `words` words.
    pub fn change_stage(&mut self, stage: usize, words: u16) {
        self.stages |= 1 << stage;
        self.stage_words[stage] = words;
    }
}

/// Persistent host mapping base pointer of a ring chunk owned and written solely by the recorder
/// thread; the owning [`Chunk`] keeps its buffer alive for the pointer's lifetime.
struct MappedPtr(*mut u8);
// SAFETY: Only the owning `Recorder` thread accesses a `Chunk`'s mapping; `Send` allows moving
// `Recorder` onto the recorder thread at startup.
unsafe impl Send for MappedPtr {}

/// A chunk of the ring: its buffer, the device address of its first byte, and its persistent
/// host mapping base pointer.
struct Chunk {
    /// Retains the allocation and its persistent mapping until the chunk is dropped.
    _buffer: Arc<NativeBuffer>,
    address: u64,
    mapped: MappedPtr,
}
/// The recorder thread's pushed blocks and stage blocks: the pushed block of each bind point,
/// the chunk being filled, full chunks in the order they can be reused, and the block each
/// stage of each bind point wrote last.
#[derive(Default)]
pub(super) struct BlockRing {
    pub(super) pushed: [PushedBlock; 2],
    current: Option<(Chunk, u64)>,
    full: VecDeque<(u64, Chunk)>,
    last: [[LastBlock; PUSHED_STAGES]; 2],
    /// Device-local host-visible memory was refused; chunks come from host memory.
    host_chunks: bool,
}
/// The words of a stage's last block and their values, kept on the CPU: the ring is
/// write-combined memory that is never read back.
#[derive(Default)]
struct LastBlock {
    /// The part the values were resolved in; an address resolved in an earlier part keeps its
    /// buffer for that part only.
    epoch: u64,
    words: SmallVec<[DriverWord; 16]>,
    values: SmallVec<[u64; 16]>,
}

/// The value of `word`; an address keeps its buffer until part `epoch` completes.
#[inline]
fn word_value(buffers: &mut BufferTable, epoch: u64, word: DriverWord) -> Result<u64> {
    match word {
        DriverWord::Address { buffer, offset } => {
            Ok(buffers.address_used(buffer.index(), epoch)? + offset)
        }
        DriverWord::Value(value) => Ok(value),
    }
}

impl BlockRing {
    /// Writes the resolved words of `(point, stage)` directly into the mapped ring chunk; returns
    /// the device address of the first word.
    fn write_block(
        &mut self,
        domain: &MemoryAllocationDomain,
        parts: &Parts,
        epoch: u64,
        (point, stage): (usize, usize),
    ) -> Result<u64> {
        let byte_len = self.last[point][stage].values.len() * size_of::<u64>();
        let size = byte_len as u64;
        if size > CHUNK_BYTES {
            return Err(Error::Unsupported("stage block larger than a ring chunk"));
        }
        let fits = self
            .current
            .as_ref()
            .is_some_and(|(_, offset)| offset + size <= CHUNK_BYTES);
        if !fits {
            self.next_block_chunk(domain, parts, epoch)?;
        }
        let values = self.last[point][stage].values.as_slice();
        let (chunk, offset) = self.current.as_mut().expect("a chunk is current");
        let at = *offset;
        *offset += size;
        // The ring holds little-endian words; every supported host stores `u64` that way.
        const _: () = assert!(cfg!(target_endian = "little"));
        // SAFETY: `chunk._buffer` keeps the persistent `CHUNK_BYTES` mapping alive,
        // `at + size <= CHUNK_BYTES`, only the recorder thread writes this range, and no
        // submitted GPU command reads `at..at + size`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                chunk.mapped.0.add(at as usize),
                byte_len,
            );
        }
        Ok(chunk.address + at)
    }

    #[cold]
    fn next_block_chunk(
        &mut self,
        domain: &MemoryAllocationDomain,
        parts: &Parts,
        epoch: u64,
    ) -> Result<()> {
        let completed = parts.completed();
        let reusable = self
            .full
            .front()
            .is_some_and(|(chunk_epoch, _)| *chunk_epoch <= completed);
        let chunk = if reusable {
            self.full.pop_front().expect("the oldest chunk completed").1
        } else {
            let buffer = self.block_chunk(domain)?;
            let address = buffer.inner.device_address()?;
            // SAFETY: The fresh chunk is unsubmitted and exclusively owned by this thread;
            // the closure reads only its persistent mapping base pointer.
            let mapped = unsafe {
                buffer
                    .inner
                    .with_owned_mapped_range_mut(0, CHUNK_BYTES, |slice| slice.as_mut_ptr())?
            };
            Chunk {
                _buffer: buffer,
                address,
                mapped: MappedPtr(mapped),
            }
        };
        if let Some((full, _)) = self.current.replace((chunk, 0)) {
            self.full.push_back((epoch, full));
        }
        Ok(())
    }

    /// A new chunk: device-local host-visible memory where the device offers it, host memory
    /// otherwise.
    fn block_chunk(&mut self, domain: &MemoryAllocationDomain) -> Result<Arc<NativeBuffer>> {
        if !self.host_chunks {
            let buffer = domain
                .allocate_gal_buffer(CHUNK_BYTES, BufferAccess::ADDRESSED_DEVICE_MEMORY_MAPPED)?;
            if buffer.is_host_mapped() {
                return Ok(buffer);
            }
            self.host_chunks = true;
        }
        domain.allocate_gal_buffer(CHUNK_BYTES, BufferAccess::ADDRESSED_HOST_MEMORY)
    }
}

impl Recorder {
    /// Applies `pushed`, whose words are `words`, to the pushed block of bind point `point`
    /// (graphics 0, compute 1).
    pub(super) fn change_pushed(
        &mut self,
        point: usize,
        pushed: &DriverPushed,
        mut words: &[DriverWord],
    ) -> Result<()> {
        if pushed.support {
            let (&support, rest) = words.split_first().expect("a support word");
            self.blocks.pushed[point].support = word_value(&mut self.buffers, self.epoch, support)?;
            words = rest;
        }
        for (stage, &count) in pushed.stage_words.iter().enumerate() {
            if pushed.stages & 1 << stage == 0 {
                continue;
            }
            let (stage_words, rest) = words.split_at(usize::from(count));
            words = rest;
            let address = if stage_words.is_empty() {
                0
            } else {
                self.stage_block((point, stage), stage_words)?
            };
            self.blocks.pushed[point].stage[stage] = address;
            if let Some(entry) = pushed_words_entry(stage) {
                let values = &self.blocks.last[point][stage].values;
                let count = stage_words.len().min(PUSHED_WORDS);
                self.blocks.pushed[point].words[entry][..count].copy_from_slice(&values[..count]);
            }
        }
        let block = &mut self.blocks.pushed[point];
        block.point_size = pushed.values.point_size;
        block.alpha_test_value = pushed.values.alpha_test_value;
        block.flags = pushed.values.flags;
        Ok(())
    }

    /// The address of a new block holding `words` for stage `stage` of bind point `point`. It
    /// holds the words the pushed block holds too: a module that replaces the stage can read them
    /// from either. Words equal to the stage's last block's in the same part keep their values.
    fn stage_block(&mut self, (point, stage): (usize, usize), words: &[DriverWord]) -> Result<u64> {
        let epoch = self.epoch;
        let last = &mut self.blocks.last[point][stage];
        if last.epoch != epoch {
            last.epoch = epoch;
            last.words.clear();
            last.values.clear();
        } else if last.words.len() > words.len() {
            last.words.truncate(words.len());
            last.values.truncate(words.len());
        }
        let result = resolve_words(&mut self.buffers, epoch, last, words).and_then(|()| {
            self.blocks
                .write_block(&self.domain, &self.submitter.parts, epoch, (point, stage))
        });
        if result.is_err() {
            let last = &mut self.blocks.last[point][stage];
            last.words.clear();
            last.values.clear();
        }
        result
    }
}

/// Brings `last` to `words`, resolving each word that differs from the one it keeps.
fn resolve_words(
    buffers: &mut BufferTable,
    epoch: u64,
    last: &mut LastBlock,
    words: &[DriverWord],
) -> Result<()> {
    let shared = last.words.len();
    for ((kept, value), &word) in last
        .words
        .iter_mut()
        .zip(last.values.iter_mut())
        .zip(&words[..shared])
    {
        if *kept != word {
            *value = word_value(buffers, epoch, word)?;
            *kept = word;
        }
    }
    for &word in &words[shared..] {
        last.values.push(word_value(buffers, epoch, word)?);
        last.words.push(word);
    }
    Ok(())
}
