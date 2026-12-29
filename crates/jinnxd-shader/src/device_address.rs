//! The tables through which a program translates a guest GPU virtual address
//! to a host device address at run time, for the global accesses
//! legalization cannot bind to a storage buffer. The translation reads them
//! and the back builds them, so their layout is defined once here.
//!
//! A program translates in one of two forms ([`crate::AddressTranslation`]).
//!
//! In the table form a GPU table, one per GPU address space, maps each 4 KiB
//! page of the 40-bit address space to a process CPU page: a directory of
//! leaf device addresses, then leaves of CPU page numbers. A copy table, one
//! per process, maps each CPU page to the device address of its current copy.
//! What writes and faults record for the back, the leaf summaries, written
//! pages and status blocks, is in host memory, which the back reads through
//! its mapping, and so is the pool that holds the writes to pages guest DRAM
//! holds no data for.
//!
//! In the segment form the address space is a row of sparse buffers, the
//! segments, one every [`SEGMENT_STRIDE`] bytes, whose pages the back binds to
//! the memory at each GPU address. The segment table holds each segment's
//! device address and the device address of its written-page bitmap; a store
//! sets its page's bit there and its segment's bit in the segment summary,
//! both in host memory.

use crate::ir::Opcode;
use crate::ssa::SsaGraph;

/// The bits of a byte offset within a page.
pub const PAGE_BITS: u32 = 12;
/// The bits of a page index within a leaf of either table.
pub const LEAF_PAGE_BITS: u32 = 14;
/// The pages of a leaf of either table.
pub const LEAF_PAGES: usize = 1 << LEAF_PAGE_BITS;

/// The bits of a guest GPU virtual address; an address at or past
/// `1 << GPU_ADDRESS_BITS` reads as unmapped.
pub(crate) const GPU_ADDRESS_BITS: u32 = 40;
/// The entries of a GPU table directory, one per leaf of 64 MiB.
pub const GPU_DIRECTORY_ENTRIES: usize = 1 << (GPU_ADDRESS_BITS - PAGE_BITS - LEAF_PAGE_BITS);
/// A GPU table directory entry with no leaf whose pages read as unmapped.
pub const GPU_LEAF_UNMAPPED: u64 = 0;
/// A GPU table directory entry with no leaf whose pages read as sparse.
pub const GPU_LEAF_SPARSE: u64 = 1;
/// The byte offset in a GPU table directory buffer of the device address of
/// the table's leaf summary, a 64-bit word after the entries.
pub const GPU_SUMMARY_ADDRESS_OFFSET: u64 = GPU_DIRECTORY_ENTRIES as u64 * 8;
/// The bytes of a GPU table directory buffer.
pub const GPU_DIRECTORY_BYTES: u64 = GPU_SUMMARY_ADDRESS_OFFSET + 8;
/// The bytes of a leaf summary, in host memory: one bit per directory
/// entry, set when a write marked a page of the leaf written.
pub const GPU_LEAF_SUMMARY_BYTES: u64 = GPU_DIRECTORY_ENTRIES as u64 / 8;

/// A GPU table leaf entry of an unmapped page; others are CPU page numbers.
pub const GPU_PAGE_UNMAPPED: u32 = 0xFFFF_FFFF;
/// A GPU table leaf entry of a sparse page.
pub const GPU_PAGE_SPARSE: u32 = 0xFFFF_FFFE;
/// The byte offset in a GPU table leaf of the device address of the leaf's
/// written pages, a 64-bit word after the 32-bit entries.
pub const GPU_LEAF_WRITTEN_ADDRESS_OFFSET: u64 = LEAF_PAGES as u64 * 4;
/// The bytes of a GPU table leaf.
pub const GPU_LEAF_BYTES: u64 = GPU_LEAF_WRITTEN_ADDRESS_OFFSET + 8;
/// The bytes of a written-page bitmap, one bit per page of a leaf.
pub const WRITTEN_PAGES_BYTES: u64 = LEAF_PAGES as u64 / 8;
/// The byte offset in a leaf's written pages of the bitmap of pages written
/// in guest DRAM; the bitmap of pages written in a cache buffer comes first.
pub(crate) const DRAM_WRITTEN_PAGES_OFFSET: u64 = WRITTEN_PAGES_BYTES;
/// The bytes of a leaf's written pages, in host memory.
pub const WRITTEN_PAGES_BUFFER_BYTES: u64 = 2 * WRITTEN_PAGES_BYTES;

/// The indices of the set bits of a leaf summary or written-page bitmap, in increasing order:
/// bit `i` of the map is bit `i % 8` of its byte `i / 8`, so read as little-endian words of
/// any width the indices count leaves or pages from the first.
pub fn set_bits<W: Copy + Into<u64>>(words: &[W]) -> impl Iterator<Item = usize> + '_ {
    let width = size_of::<W>() * 8;
    words.iter().enumerate().flat_map(move |(index, &word)| {
        let mut bits: u64 = word.into();
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(index * width + bit)
        })
    })
}

/// The bits of a process CPU address.
pub const CPU_ADDRESS_BITS: u32 = 39;
/// The entries of a copy table directory: the device address of a leaf, or
/// 0 for none.
pub const COPY_DIRECTORY_ENTRIES: usize = 1 << (CPU_ADDRESS_BITS - PAGE_BITS - LEAF_PAGE_BITS);
/// The byte offset in a copy table directory buffer of the device address of
/// the process's pool, a 64-bit word after the entries.
pub const COPY_POOL_ADDRESS_OFFSET: u64 = COPY_DIRECTORY_ENTRIES as u64 * 8;
/// The byte offset in a copy table directory buffer of the pool's
/// [`POOL_SLOT_BITS`], a 32-bit word, from which programs derive the pool's
/// layout.
pub const COPY_POOL_SLOT_BITS_OFFSET: u64 = COPY_POOL_ADDRESS_OFFSET + 8;
/// The bytes of a copy table directory buffer.
pub const COPY_DIRECTORY_BYTES: u64 = COPY_POOL_SLOT_BITS_OFFSET + 8;
/// The bit of a copy table leaf entry set when the page's copy is in guest
/// DRAM rather than in a cache buffer. An entry of 0 is a page with no copy.
pub const COPY_IN_DRAM: u64 = 1;
/// The alignment of the device address of a page's copy, which a copy
/// table leaf entry holds with [`COPY_IN_DRAM`] cleared. A copy in DRAM is
/// a whole imported page; a cache buffer's copy is not page-aligned, since
/// the renderer places buffers at smaller alignments. A global access is at
/// most this many bytes and naturally aligned, so it stays aligned.
pub const COPY_ADDRESS_ALIGNMENT: u64 = 16;
/// The copy table leaf entry of a page whose guest DRAM holds no data: the
/// first write to the page claims a pool page that holds its writes, and a
/// read before that reads zero. It has [`COPY_IN_DRAM`] set, so writes mark
/// the page written in DRAM.
pub const COPY_HOLE: u64 = 3;
/// The bytes of a copy table leaf, 64 bits per page.
pub const COPY_LEAF_BYTES: u64 = LEAF_PAGES as u64 * 8;

/// The bits of a pool slot index. Programs read it from the copy table
/// directory, so it can change without translating them again; the offsets
/// below follow from it.
pub const POOL_SLOT_BITS: u32 = 14;
/// The pages the pool holds: writes to pages guest DRAM holds no data for,
/// from their first write until the back copies them to DRAM.
pub const POOL_SLOTS: usize = 1 << POOL_SLOT_BITS;
/// The byte offset in the pool of its keys, a 32-bit word per slot: the CPU
/// page number of the page the slot holds plus one, or 0 for a free slot.
/// Slots are found by open addressing from a hash of the page number.
pub const POOL_KEYS_OFFSET: u64 = 0;
/// The byte offset in the pool of the written words, a bitmap of a page's
/// 32-bit words per slot.
pub const POOL_WRITTEN_OFFSET: u64 = POOL_KEYS_OFFSET + POOL_SLOTS as u64 * 4;
/// The bytes of a slot's written words.
pub const POOL_WRITTEN_BYTES: u64 = (1 << PAGE_BITS) / 4 / 8;
/// The byte offset in the pool of the pages, one per slot.
pub const POOL_PAGES_OFFSET: u64 = POOL_WRITTEN_OFFSET + POOL_SLOTS as u64 * POOL_WRITTEN_BYTES;
/// The byte offset in the pool of the claimed-slot count, a 32-bit word that
/// each write claiming a slot increments, followed by the list of the
/// claimed slots, a 32-bit word per claim in claim order.
pub const POOL_CLAIMED_OFFSET: u64 = POOL_PAGES_OFFSET + ((POOL_SLOTS as u64) << PAGE_BITS);
/// The bytes of the pool, in host memory.
pub const POOL_BYTES: u64 = POOL_CLAIMED_OFFSET + 4 + POOL_SLOTS as u64 * 4;
/// The multiplier of the hash of a page number that picks its first slot.
pub(crate) const POOL_HASH: u32 = 0x9E37_79B1;

/// The byte offset in a channel's status block, in host memory, of the
/// fault flag: a 32-bit word the channel's first fault sets to
/// [`STATUS_UNMAPPED`] or [`STATUS_POOL_FULL`].
pub const STATUS_FAULT: u64 = 0;
/// The fault flag of an access to an unmapped page.
pub const STATUS_UNMAPPED: u32 = 1;
/// The fault flag of a write to a page guest DRAM holds no data for that
/// found no free pool slot.
pub const STATUS_POOL_FULL: u32 = 2;
/// The byte offsets in the status block of the low and high words of the
/// GPU address the faulting access read or wrote.
pub const STATUS_FAULT_ADDRESS: [u64; 2] = [4, 8];
/// The bytes of a status block.
pub const STATUS_BYTES: u64 = 12;

/// Byte size of one direct physical-leaf read entry:
/// `uvec4(base_bda_lo, base_bda_hi, start_byte_in_leaf, len_bytes_in_leaf)`.
pub const DIRECT_DIRECTORY_ENTRY_BYTES: u64 = 16;
/// Byte size of the direct physical-leaf read directory, one 16-byte entry per
/// 64 MiB physical leaf (`COPY_DIRECTORY_ENTRIES`).
pub const DIRECT_DIRECTORY_BYTES: u64 =
    COPY_DIRECTORY_ENTRIES as u64 * DIRECT_DIRECTORY_ENTRY_BYTES;

/// The byte offset in the support buffer of the GPU table directory's
/// device address, a 64-bit word.
pub const SUPPORT_GPU_DIRECTORY_OFFSET: u32 = crate::spirv::SUPPORT_BUFFER_BYTES;
/// The byte offset in the support buffer of the copy table directory's
/// device address, a 64-bit word.
pub(crate) const SUPPORT_COPY_DIRECTORY_OFFSET: u32 = SUPPORT_GPU_DIRECTORY_OFFSET + 8;
/// The byte offset in the support buffer of the device address of the
/// channel's status block, a 64-bit word.
pub(crate) const SUPPORT_STATUS_OFFSET: u32 = SUPPORT_COPY_DIRECTORY_OFFSET + 8;
/// The byte offset in the support buffer of the direct physical-leaf read
/// directory's device address, a 64-bit word (0 when unused).
pub const SUPPORT_DIRECT_DIRECTORY_OFFSET: u32 = SUPPORT_STATUS_OFFSET + 8;
/// The bytes of the support buffer of a program with address accesses: the
/// support buffer with the four addresses after it, in whole 16-byte
/// elements.
pub const ADDRESS_SUPPORT_BUFFER_BYTES: u32 =
    (SUPPORT_DIRECT_DIRECTORY_OFFSET + 8).next_multiple_of(16);

/// The bits of the byte offset within a segment's stride: segment `i` holds
/// the GPU addresses from `i << SEGMENT_STRIDE_BITS`.
pub const SEGMENT_STRIDE_BITS: u32 = 30;
/// The distance between the GPU addresses of consecutive segments.
pub const SEGMENT_STRIDE: u64 = 1 << SEGMENT_STRIDE_BITS;
/// The bytes of a segment's sparse buffer: its 1 GiB stride and a gigabyte past
/// it, bound as far as buffer ranges reach, so that a range starting in a stride
/// lies in its segment whole while staying within the 2 GiB `maxBufferSize`
/// limit of Vulkan 1.3 devices.
pub const SEGMENT_BYTES: u64 = 2 << 30;
/// The bytes of a bind unit of a segment: the sparse alignment the address
/// space requires and the mapping unit of a virtual memory pool.
pub const SEGMENT_UNIT_BYTES: u64 = 1 << 16;
/// The entries of the segment table, one per stride of the GPU address
/// space. An address at or past `1 << GPU_ADDRESS_BITS` wraps into it.
pub const SEGMENT_ENTRIES: usize = 1 << (GPU_ADDRESS_BITS - SEGMENT_STRIDE_BITS);
/// The bytes of a segment table entry: the segment's device address, then
/// the device address of its written-page bitmap.
pub const SEGMENT_ENTRY_BYTES: u64 = 16;
/// The byte offset in a segment table entry of the written-page bitmap's
/// device address.
pub const SEGMENT_WRITTEN_ADDRESS_OFFSET: u64 = 8;
/// The bytes of the segment table.
pub const SEGMENT_TABLE_BYTES: u64 = SEGMENT_ENTRIES as u64 * SEGMENT_ENTRY_BYTES;
/// The bytes of a segment's written-page bitmap, in host memory: one bit per
/// page of its stride.
pub const SEGMENT_WRITTEN_BYTES: u64 = SEGMENT_STRIDE >> PAGE_BITS >> 3;
/// The bytes of the segment summary, in host memory: one bit per segment
/// table entry, set when a store marked a page of the segment written.
pub const SEGMENT_SUMMARY_BYTES: u64 = SEGMENT_ENTRIES as u64 / 8;
/// The byte offset in the support buffer of the segment table's device
/// address, a 64-bit word.
pub(crate) const SUPPORT_SEGMENT_TABLE_OFFSET: u32 = SUPPORT_GPU_DIRECTORY_OFFSET;
/// The byte offset in the support buffer of the segment summary's device
/// address, a 64-bit word.
pub(crate) const SUPPORT_SEGMENT_SUMMARY_OFFSET: u32 = SUPPORT_COPY_DIRECTORY_OFFSET;

/// How a program uses guest global memory through device addresses, in
/// increasing order of what the back must do around its commands.
#[derive(
    serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash,
)]
pub enum GlobalAddressUse {
    /// The program has no address access.
    None,
    /// Every address access is a load, including volatile loads; the program
    /// marks no page written.
    Read,
    /// An address access stores or updates memory and marks its page
    /// written.
    Write,
}

impl GlobalAddressUse {
    pub(crate) fn of<'a>(graphs: impl Iterator<Item = &'a SsaGraph>) -> Self {
        graphs
            .flat_map(|graph| &graph.graph.blocks)
            .flat_map(|block| &block.operations)
            .fold(Self::None, |usage, operation| match operation.opcode {
                Opcode::StoreAddress { .. }
                | Opcode::AtomicAddress { .. }
                | Opcode::CompareExchangeAddress => Self::Write,
                Opcode::LoadAddress { .. } if usage == Self::None => Self::Read,
                _ => usage,
            })
    }
}

/// The address accesses of a SPIR-V module this crate emitted: its calls to
/// a translation, the only functions it emits that return a 64-bit integer.
/// The driver inlines the translation at every access, so the count sets
/// most of the module's compile time and memory. A module in the segment
/// form translates in place and counts none.
pub fn address_accesses(words: &[u32]) -> usize {
    const HEADER_WORDS: usize = 5;
    const OP_TYPE_INT: u32 = 21;
    const OP_FUNCTION_CALL: u32 = 57;
    let mut ulong = None;
    let mut calls = 0;
    let mut rest = words.get(HEADER_WORDS..).unwrap_or_default();
    while let Some(&first) = rest.first() {
        let length = (first >> 16) as usize;
        let Some(instruction) = rest.get(..length.max(1)) else {
            break;
        };
        match (first & 0xFFFF, instruction) {
            (OP_TYPE_INT, &[_, id, 64, 0]) => ulong = Some(id),
            (OP_FUNCTION_CALL, &[_, result_type, ..]) if Some(result_type) == ulong => calls += 1,
            _ => {}
        }
        rest = &rest[length.max(1)..];
    }
    calls
}
