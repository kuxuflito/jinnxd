//! The shader's two address tables over the executor's pool windows.
mod mappings;

use super::{HostPools, PoolRanges};
use jinnxd_gpu::{HostDriverContext, HostDriverError};
use jinnxd_shader::device_address::{
    COPY_DIRECTORY_BYTES, COPY_DIRECTORY_ENTRIES, COPY_HOLE, COPY_IN_DRAM, COPY_LEAF_BYTES,
    DIRECT_DIRECTORY_BYTES, DIRECT_DIRECTORY_ENTRY_BYTES, GPU_DIRECTORY_BYTES,
    GPU_DIRECTORY_ENTRIES, GPU_LEAF_BYTES, GPU_LEAF_SPARSE, GPU_LEAF_SUMMARY_BYTES,
    GPU_LEAF_WRITTEN_ADDRESS_OFFSET, GPU_PAGE_SPARSE, GPU_SUMMARY_ADDRESS_OFFSET, GlobalAddressUse,
    LEAF_PAGES, PAGE_BITS, STATUS_BYTES, STATUS_FAULT, STATUS_FAULT_ADDRESS, STATUS_POOL_FULL,
    STATUS_UNMAPPED, WRITTEN_PAGES_BUFFER_BYTES, WRITTEN_PAGES_BYTES, set_bits,
};
use jinnxd_vulkan::{
    driver::{DriverRange, DriverRecorder},
    gal::{BufferAccess, MappedBuffer, OwnedBuffer},
};
use std::ops::Range;

const LEAF_BYTES: u64 = (LEAF_PAGES as u64) << PAGE_BITS;
/// Minimum contiguous 1:1 linear span in a 64 MiB physical leaf worth publishing to the
/// direct-read directory.
const MIN_DIRECT_BYTES: u32 = 64 * 1024;

/// Computes the 16-byte direct-read entry `[base_bda_lo, base_bda_hi, start_byte, len_bytes]` for
/// the longest contiguous 1:1 linear page run in a physical leaf, or `[0; 4]` when none qualifies.
fn longest_direct_leaf_entry(
    first_page: u32,
    gpu_entries: &[u32],
    copy_entries: &[u64],
) -> [u32; 4] {
    const PAGE_BYTES: u64 = 1 << PAGE_BITS;
    let mut best_pages = 0usize;
    let mut best_start = 0usize;
    let mut best_bda = 0u64;
    let mut run_start = 0usize;
    let mut run_len = 0usize;
    let mut run_bda = 0u64;
    for (p, (&gpu, &copy)) in gpu_entries.iter().zip(copy_entries).enumerate() {
        let valid = gpu == first_page + p as u32 && copy != 0 && copy != COPY_HOLE;
        if valid {
            let bda = copy & !COPY_IN_DRAM;
            if run_len > 0 && bda == run_bda + (run_len as u64) * PAGE_BYTES {
                run_len += 1;
            } else {
                if run_len > best_pages {
                    best_pages = run_len;
                    best_start = run_start;
                    best_bda = run_bda;
                }
                run_start = p;
                run_len = 1;
                run_bda = bda;
            }
        } else if run_len > 0 {
            if run_len > best_pages {
                best_pages = run_len;
                best_start = run_start;
                best_bda = run_bda;
            }
            run_len = 0;
        }
    }
    if run_len > best_pages {
        best_pages = run_len;
        best_start = run_start;
        best_bda = run_bda;
    }
    let len_bytes = (best_pages as u32) << PAGE_BITS;
    if len_bytes < MIN_DIRECT_BYTES {
        return [0; 4];
    }
    let start_byte = (best_start as u32) << PAGE_BITS;
    let base_bda = best_bda.wrapping_sub(u64::from(start_byte));
    [
        base_bda as u32,
        (base_bda >> 32) as u32,
        start_byte,
        len_bytes,
    ]
}

/// A device-local table whose address stays fixed as its entries change.
struct TableBuffer {
    _buffer: OwnedBuffer,
    address: u64,
    range: DriverRange,
}

impl TableBuffer {
    fn new(
        size: u64,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Self, HostDriverError> {
        let buffer = context
            .gal()
            .create_owned_buffer(size as i32, BufferAccess::DEVICE_MEMORY)?;
        let address = context.gal().buffer_device_address(&buffer)?;
        let range = DriverRange {
            buffer: recorder.add_buffer(*buffer)?,
            offset: 0,
            size,
        };
        Ok(Self {
            _buffer: buffer,
            address,
            range,
        })
    }

    fn write(
        &self,
        offset: u64,
        bytes: &[u8],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        recorder.write_buffer(
            &DriverRange {
                offset,
                size: bytes.len() as u64,
                ..self.range
            },
            bytes,
        )?;
        Ok(())
    }
}

struct Leaf<T> {
    buffer: TableBuffer,
    entries: Box<[T]>,
}

struct MappedTable {
    buffer: MappedBuffer,
}

impl MappedTable {
    fn new(
        size: u64,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Self, HostDriverError> {
        let buffer = context.gal().create_mapped_buffer(size as i32)?;
        recorder.add_buffer(*buffer.buffer)?;
        Ok(Self { buffer })
    }

    fn address(&self) -> u64 {
        self.buffer.device_address
    }
}

struct GpuLeaf {
    pages: Leaf<u32>,
    written: MappedTable,
}

/// A virtual leaf can change CPU pages while a store through its old mapping is in flight.
struct WrittenMapping {
    written: MappedTable,
    pages: Box<[u32]>,
}

/// One owner of the directories, leaves and staging space. GPU readers see updates in
/// command order, and the host mirrors each leaf to upload only the runs that changed.
pub(super) struct AddressTables {
    gpu: TableBuffer,
    copies: TableBuffer,
    direct: TableBuffer,
    direct_entries: Box<[[u32; 4]]>,
    gpu_leaves: Vec<Option<GpuLeaf>>,
    copy_leaves: Vec<Option<Leaf<u64>>>,
    summary: MappedTable,
    status: MappedTable,
    last_read: Option<u64>,
    last_store: Option<(u64, u64)>,
    retired_mappings: Vec<WrittenMapping>,
    spare_mappings: Vec<WrittenMapping>,
    pub(super) ranges: Vec<(u64, u64, u32)>,
    pub(super) revision: u64,
    /// Ranges taken from the pools for this pass. Imports may dirty more for the next pass.
    dirty: Vec<Range<u64>>,
    gpu_entries: Vec<u32>,
    copy_entries: Vec<u64>,
    bytes: Vec<u8>,
}

impl AddressTables {
    pub(super) fn new(
        pools: &PoolRanges,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Self, HostDriverError> {
        let gpu = TableBuffer::new(GPU_DIRECTORY_BYTES, recorder, context)?;
        let copies = TableBuffer::new(COPY_DIRECTORY_BYTES, recorder, context)?;
        let direct = TableBuffer::new(DIRECT_DIRECTORY_BYTES, recorder, context)?;
        let summary = MappedTable::new(GPU_LEAF_SUMMARY_BYTES, recorder, context)?;
        let status = MappedTable::new(STATUS_BYTES, recorder, context)?;
        let mut bytes = Vec::with_capacity(GPU_DIRECTORY_BYTES as usize);
        for _ in 0..GPU_DIRECTORY_ENTRIES {
            bytes.extend_from_slice(&GPU_LEAF_SPARSE.to_le_bytes());
        }
        bytes.resize(GPU_DIRECTORY_BYTES as usize, 0);
        bytes[GPU_SUMMARY_ADDRESS_OFFSET as usize..]
            .copy_from_slice(&summary.address().to_le_bytes());
        gpu.write(0, &bytes, recorder)?;
        recorder.fill_buffer(&copies.range, 0);
        recorder.fill_buffer(&direct.range, 0);
        Ok(Self {
            gpu,
            copies,
            direct,
            direct_entries: vec![[0; 4]; COPY_DIRECTORY_ENTRIES].into_boxed_slice(),
            gpu_leaves: (0..GPU_DIRECTORY_ENTRIES).map(|_| None).collect(),
            copy_leaves: (0..COPY_DIRECTORY_ENTRIES).map(|_| None).collect(),
            summary,
            status,
            last_read: None,
            last_store: None,
            retired_mappings: Vec::new(),
            spare_mappings: Vec::new(),
            ranges: pools.ranges.to_vec(),
            revision: pools.revision,
            dirty: Vec::new(),
            gpu_entries: vec![GPU_PAGE_SPARSE; LEAF_PAGES],
            copy_entries: vec![0; LEAF_PAGES],
            bytes,
        })
    }

    pub(super) fn bindings(&self) -> [u64; 4] {
        [
            self.gpu.address,
            self.copies.address,
            self.status.address(),
            self.direct.address,
        ]
    }

    /// Updates the leaves the pools marked dirty; `entry` names the request in a fault.
    pub(super) fn flush(
        &mut self,
        pools: &mut HostPools,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        let mut dirty = std::mem::take(&mut self.dirty);
        while pools.take_address_dirty(&mut dirty) {
            dirty.sort_unstable_by_key(|range| range.start);
            let mut next = 0;
            for range in dirty.drain(..) {
                let first = (range.start / LEAF_BYTES) as usize;
                let end = range.end.div_ceil(LEAF_BYTES) as usize;
                for leaf in next.max(first)..end {
                    self.flush_leaf(leaf, pools, entry, recorder, context)?;
                }
                next = next.max(end);
            }
        }
        self.dirty = dirty;
        Ok(())
    }

    fn flush_leaf(
        &mut self,
        index: usize,
        pools: &mut HostPools,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        self.gpu_entries.fill(GPU_PAGE_SPARSE);
        let start = index as u64 * LEAF_BYTES;
        let range = start..start + LEAF_BYTES;
        if index < COPY_DIRECTORY_ENTRIES {
            self.flush_copies(index, range, pools, entry, recorder, context)?;
        } else {
            pools.fill_virtual_pages(range, &mut self.gpu_entries);
        }
        self.flush_gpu(index, recorder, context)
    }

    fn flush_copies(
        &mut self,
        index: usize,
        range: Range<u64>,
        pools: &mut HostPools,
        entry: &'static str,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        self.copy_entries.fill(0);
        pools.fill_address_copies(
            range.clone(),
            &mut self.copy_entries,
            entry,
            recorder,
            context,
        )?;
        let first_page = (range.start >> PAGE_BITS) as u32;
        for (at, (gpu, copy)) in self
            .gpu_entries
            .iter_mut()
            .zip(&self.copy_entries)
            .enumerate()
        {
            if *copy != 0 {
                *gpu = first_page + at as u32;
            }
        }
        pools.fill_virtual_copies(range, &mut self.copy_entries, entry, recorder, context)?;
        for copy in &mut self.copy_entries {
            if *copy != 0 {
                *copy |= COPY_IN_DRAM;
            }
        }
        let direct_entry =
            longest_direct_leaf_entry(first_page, &self.gpu_entries, &self.copy_entries);
        if self.direct_entries[index] != direct_entry {
            self.direct_entries[index] = direct_entry;
            let mut raw = [0u8; DIRECT_DIRECTORY_ENTRY_BYTES as usize];
            for (i, word) in direct_entry.into_iter().enumerate() {
                raw[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
            }
            self.direct
                .write(index as u64 * DIRECT_DIRECTORY_ENTRY_BYTES, &raw, recorder)?;
        }
        if let Some(leaf) = &mut self.copy_leaves[index] {
            leaf.update(
                &self.copy_entries,
                &mut self.bytes,
                u64::to_le_bytes,
                recorder,
            )?;
        } else if self.copy_entries.iter().any(|&entry| entry != 0) {
            let buffer = TableBuffer::new(COPY_LEAF_BYTES, recorder, context)?;
            write_entries(
                &buffer,
                0,
                &self.copy_entries,
                &mut self.bytes,
                u64::to_le_bytes,
                recorder,
            )?;
            self.copies
                .write(index as u64 * 8, &buffer.address.to_le_bytes(), recorder)?;
            self.copy_leaves[index] = Some(Leaf {
                buffer,
                entries: self.copy_entries.clone().into_boxed_slice(),
            });
        }
        Ok(())
    }

    fn flush_gpu(
        &mut self,
        index: usize,
        recorder: &mut DriverRecorder,
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        if let Some(leaf) = &mut self.gpu_leaves[index] {
            if index >= COPY_DIRECTORY_ENTRIES
                && self.last_store.is_some()
                && leaf.pages.entries.as_ref() != self.gpu_entries.as_slice()
            {
                let mut mapping = match self.spare_mappings.pop() {
                    Some(mapping) => mapping,
                    None => WrittenMapping {
                        written: MappedTable::new(WRITTEN_PAGES_BUFFER_BYTES, recorder, context)?,
                        pages: vec![GPU_PAGE_SPARSE; LEAF_PAGES].into_boxed_slice(),
                    },
                };
                mapping.pages.copy_from_slice(&leaf.pages.entries);
                leaf.pages.buffer.write(
                    GPU_LEAF_WRITTEN_ADDRESS_OFFSET,
                    &mapping.written.address().to_le_bytes(),
                    recorder,
                )?;
                std::mem::swap(&mut mapping.written, &mut leaf.written);
                self.retired_mappings.push(mapping);
            }
            leaf.pages.update(
                &self.gpu_entries,
                &mut self.bytes,
                u32::to_le_bytes,
                recorder,
            )?;
        } else if self
            .gpu_entries
            .iter()
            .any(|&entry| entry != GPU_PAGE_SPARSE)
        {
            let buffer = TableBuffer::new(GPU_LEAF_BYTES, recorder, context)?;
            let written = MappedTable::new(WRITTEN_PAGES_BUFFER_BYTES, recorder, context)?;
            write_entries(
                &buffer,
                0,
                &self.gpu_entries,
                &mut self.bytes,
                u32::to_le_bytes,
                recorder,
            )?;
            buffer.write(
                GPU_LEAF_WRITTEN_ADDRESS_OFFSET,
                &written.address().to_le_bytes(),
                recorder,
            )?;
            self.gpu
                .write(index as u64 * 8, &buffer.address.to_le_bytes(), recorder)?;
            self.gpu_leaves[index] = Some(GpuLeaf {
                pages: Leaf {
                    buffer,
                    entries: self.gpu_entries.clone().into_boxed_slice(),
                },
                written,
            });
        }
        Ok(())
    }

    pub(super) fn record_access(&mut self, usage: GlobalAddressUse, completion: u64, epoch: u64) {
        match usage {
            GlobalAddressUse::Read => self.last_read = Some(completion),
            GlobalAddressUse::Write => self.last_store = Some((completion, epoch)),
            GlobalAddressUse::None => unreachable!("only address programs prepare the tables"),
        }
    }

    /// Whether a store's completion is not known yet.
    pub(super) fn has_unfinished_store(&self) -> bool {
        self.last_store.is_some()
    }

    pub(super) fn has_access_at(&self, completion: u64) -> bool {
        self.last_read == Some(completion)
            || self
                .last_store
                .is_some_and(|(store_completion, _)| store_completion == completion)
    }

    /// Takes written CPU page addresses once no store can still mark the bitmaps. Returns the
    /// GPU epoch of the retired stores when any completed here.
    pub(super) fn take_written(
        &mut self,
        retired: u64,
        addresses: &mut Vec<u64>,
    ) -> Result<Option<u64>, HostDriverError> {
        let Some((completion, epoch)) = self.last_store else {
            return Ok(None);
        };
        if completion > retired {
            return Ok(None);
        }
        self.last_store = None;
        let mut summary = [0u64; GPU_LEAF_SUMMARY_BYTES as usize / size_of::<u64>()];
        // SAFETY: The last store completion covers every writer, and only this owner reads it.
        unsafe {
            self.summary
                .buffer
                .take_bits(0, GPU_LEAF_SUMMARY_BYTES, |index| {
                    summary[index / 64] |= 1 << (index % 64);
                })?;
        }
        for index in set_bits(&summary) {
            let leaf = self.gpu_leaves[index]
                .as_mut()
                .expect("the shader marks only present GPU leaves");
            take_leaf_writes(&mut leaf.written, addresses, |page| {
                if index < COPY_DIRECTORY_ENTRIES {
                    (index * LEAF_PAGES + page) as u32
                } else {
                    leaf.pages.entries[page]
                }
            })?;
        }
        for mut mapping in self.retired_mappings.drain(..) {
            take_leaf_writes(&mut mapping.written, addresses, |page| mapping.pages[page])?;
            self.spare_mappings.push(mapping);
        }
        Ok(Some(epoch))
    }

    /// Takes the status block after the last command that may record a fault has completed.
    pub(super) fn take_fault(&mut self, retired: u64) -> Result<(), HostDriverError> {
        if self
            .last_read
            .max(self.last_store.map(|(completion, _)| completion))
            .is_none_or(|completion| completion > retired)
        {
            return Ok(());
        }
        self.last_read = None;
        let mut bytes = [0; STATUS_BYTES as usize];
        self.status.buffer.read(0, &mut bytes)?;
        let word =
            |offset: u64| u32::from_le_bytes(bytes[offset as usize..][..4].try_into().unwrap());
        let [low, high] = STATUS_FAULT_ADDRESS.map(word);
        let address = u64::from(low) | (u64::from(high) << 32);
        let fault = match word(STATUS_FAULT) {
            0 => return Ok(()),
            STATUS_UNMAPPED => AddressFault::Unmapped { address },
            STATUS_POOL_FULL => AddressFault::PoolFull { address },
            flag => unreachable!("translations set no status flag {flag}"),
        };
        self.status
            .buffer
            .write(STATUS_FAULT, &0u32.to_le_bytes())?;
        Err(Box::new(fault))
    }
}

/// The first shader access through a guest GPU address that a submission could not complete.
#[derive(Debug)]
enum AddressFault {
    /// No pool maps the address.
    Unmapped { address: u64 },
    /// A store at the address reached a page guest DRAM holds no data for, and every page of
    /// the host's store pool held another page's writes.
    PoolFull { address: u64 },
}
impl std::fmt::Display for AddressFault {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unmapped { address } => {
                write!(
                    formatter,
                    "a shader accessed unmapped GPU address {address:#x}"
                )
            }
            Self::PoolFull { address } => write!(
                formatter,
                "a shader store at GPU address {address:#x} found the store pool full"
            ),
        }
    }
}
impl std::error::Error for AddressFault {}

fn take_leaf_writes(
    written: &mut MappedTable,
    addresses: &mut Vec<u64>,
    cpu_page: impl Fn(usize) -> u32,
) -> Result<(), HostDriverError> {
    // SAFETY: This runs after the last store completed and the mapping has one CPU owner.
    // Every copy is in guest DRAM and marks only its bitmap.
    unsafe {
        written
            .buffer
            .take_bits(WRITTEN_PAGES_BYTES, WRITTEN_PAGES_BYTES, |page| {
                addresses.push(u64::from(cpu_page(page)) << PAGE_BITS);
            })?;
    }
    Ok(())
}

impl<T: Copy + Eq> Leaf<T> {
    fn update<const WIDTH: usize>(
        &mut self,
        entries: &[T],
        bytes: &mut Vec<u8>,
        encode: fn(T) -> [u8; WIDTH],
        recorder: &mut DriverRecorder,
    ) -> Result<(), HostDriverError> {
        let mut at = 0;
        while at < entries.len() {
            let Some(first) = self.entries[at..]
                .iter()
                .zip(&entries[at..])
                .position(|(old, new)| old != new)
            else {
                break;
            };
            let first = at + first;
            at = first
                + self.entries[first..]
                    .iter()
                    .zip(&entries[first..])
                    .take_while(|(old, new)| old != new)
                    .count();
            let changed = &entries[first..at];
            write_entries(&self.buffer, first, changed, bytes, encode, recorder)?;
            self.entries[first..at].copy_from_slice(changed);
        }
        Ok(())
    }
}

fn write_entries<T: Copy, const WIDTH: usize>(
    buffer: &TableBuffer,
    first: usize,
    entries: &[T],
    bytes: &mut Vec<u8>,
    encode: fn(T) -> [u8; WIDTH],
    recorder: &mut DriverRecorder,
) -> Result<(), HostDriverError> {
    bytes.clear();
    bytes.extend(entries.iter().flat_map(|&entry| encode(entry)));
    buffer.write((first * WIDTH) as u64, bytes, recorder)
}
