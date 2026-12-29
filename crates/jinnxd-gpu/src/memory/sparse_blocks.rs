//! Sparse regions whose 4 MiB blocks get memory on their first GPU write,
//! until the game maps its own tiles there.
use super::{GpuAddressSpace, PAGE_MASK, PAGE_SIZE, SPARSE};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

/// The bytes one block covers; a region's last block may be shorter.
const SPARSE_BLOCK_SIZE: u64 = 4 << 20;

/// Gives a sparse block memory. It calls only the kernel, never the GPU
/// crate, so a GPU write can call it from inside a cache operation.
pub trait SparseBacker: Send + Sync {
    /// The CPU address of `size` bytes of zeroed memory, or `None` when none
    /// is left.
    fn back(&self, size: u64) -> Option<u64>;
    /// Frees memory `back` gave that no page ever pointed at.
    fn release(&self, cpu: u64, size: u64);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Block {
    Unbacked,
    /// The CPU address of the block's memory.
    Backed(u64),
    /// No memory could be had; the block stays sparse.
    Failed,
}

/// Where a page's block lies in its region.
struct BlockAt {
    index: usize,
    start: u64,
    size: u64,
}

struct Region {
    end: u64,
    blocks: Vec<Block>,
    backer: Arc<dyn SparseBacker>,
    /// A block of the region failed and the warning was logged.
    warned: bool,
}

/// A block's range and the CPU address of its memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackedBlock {
    pub address: u64,
    pub size: u64,
    pub cpu: u64,
}

/// The regions of one address space whose blocks back on write, shared by
/// its writer and read views. The lock is held only to read or change block
/// states: never while calling the backer, the caches or the writer.
#[derive(Default)]
pub(super) struct SparseBlocks {
    state: Mutex<State>,
    /// The number of regions, so that address spaces without any, such as
    /// every Switch 1 one, check for them without the lock.
    regions: AtomicUsize,
    /// `State::pending` is not empty; read before each command buffer, so
    /// that the check takes no lock.
    pending: AtomicBool,
}

#[derive(Default)]
struct State {
    regions: BTreeMap<u64, Region>,
    /// Ranges backed since the caches last heard of a mapping change.
    pending: Vec<Range<u64>>,
}

/// What backing the block holding a page found.
enum Backing {
    /// The page lies in no region that backs on write.
    Outside,
    /// The block has memory, at this CPU address of the page.
    Memory(u64),
    /// The block has no memory and gets none for this write.
    Dropped,
}

impl State {
    /// The region holding `address` and where its block lies.
    fn find(&mut self, address: u64) -> Option<(&mut Region, BlockAt)> {
        let (&start, region) = self.regions.range_mut(..=address).next_back()?;
        if address >= region.end {
            return None;
        }
        let index = ((address - start) / SPARSE_BLOCK_SIZE) as usize;
        let block_start = start + index as u64 * SPARSE_BLOCK_SIZE;
        let size = (region.end - block_start).min(SPARSE_BLOCK_SIZE);
        Some((
            region,
            BlockAt {
                index,
                start: block_start,
                size,
            },
        ))
    }
}

impl SparseBlocks {
    pub(super) fn has_pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }
    pub(super) fn take_pending(&self) -> Vec<Range<u64>> {
        let mut state = self.state.lock().unwrap();
        self.pending.store(false, Ordering::Release);
        std::mem::take(&mut state.pending)
    }
    fn has_regions(&self) -> bool {
        self.regions.load(Ordering::Acquire) != 0
    }
    pub(super) fn insert(&self, address: u64, size: u64, backer: Arc<dyn SparseBacker>) {
        let blocks = size.div_ceil(SPARSE_BLOCK_SIZE) as usize;
        self.regions.fetch_add(1, Ordering::AcqRel);
        self.state.lock().unwrap().regions.insert(
            address,
            Region {
                end: address + size,
                blocks: vec![Block::Unbacked; blocks],
                backer,
                warned: false,
            },
        );
    }
    /// Ends write backing in the region at `address` and returns its backed
    /// blocks, which the caller unmaps and frees.
    pub(super) fn remove(&self, address: u64) -> Vec<BackedBlock> {
        let Some(region) = self.state.lock().unwrap().regions.remove(&address) else {
            return Vec::new();
        };
        self.regions.fetch_sub(1, Ordering::AcqRel);
        region
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(index, block)| match *block {
                Block::Backed(cpu) => {
                    let start = address + index as u64 * SPARSE_BLOCK_SIZE;
                    Some(BackedBlock {
                        address: start,
                        size: (region.end - start).min(SPARSE_BLOCK_SIZE),
                        cpu,
                    })
                }
                Block::Unbacked | Block::Failed => None,
            })
            .collect()
    }
}

impl GpuAddressSpace {
    /// Reserves an unmapped range as sparse pages whose 4 MiB blocks
    /// `backer` gives memory on their first nonzero GPU write.
    pub fn reserve_backed_sparse(
        &mut self,
        address: u64,
        size: u64,
        backer: Arc<dyn SparseBacker>,
    ) -> Result<(), super::MapError> {
        self.reserve_sparse(address, size)?;
        self.table.blocks.insert(address, size, backer);
        Ok(())
    }

    /// Ends write backing in the region at `address`, which then keeps the
    /// plain sparse rules: the game maps its own tiles there from now on.
    /// Returns the backed blocks, still mapped, for the caller to unmap and
    /// free after the work admitted before.
    pub fn end_sparse_backing(&mut self, address: u64) -> Vec<BackedBlock> {
        self.publish_backings();
        self.table.blocks.remove(address)
    }

    /// Notifies the caches of the blocks backed since the last call, as a
    /// mapping change does. Called where no cache callback is on the stack:
    /// before each command buffer and before each change of the mappings,
    /// by the holder of the writer's mutex, so that no two publications of
    /// the address space overlap.
    pub(crate) fn publish_backings(&mut self) {
        for range in self.table.blocks.take_pending() {
            self.notify(range.start, range.end, |_| {});
        }
    }

    pub(crate) fn has_pending_backings(&self) -> bool {
        self.table.blocks.has_pending()
    }

    /// Gives memory to the unbacked blocks of `address..address + size`
    /// before a buffer that the GPU writes is bound there, so that the
    /// buffer has guest memory to keep its data in. The buffer cache
    /// translates the range after this and sees the memory.
    pub(crate) fn back_for_write(&self, address: u64, size: u64) {
        if !self.table.blocks.has_regions() || size == 0 {
            return;
        }
        let end = address.saturating_add(size);
        let mut page = address & !PAGE_MASK;
        while page < end {
            page = if self.pte(page) == SPARSE {
                self.back_block(page, true).1
            } else {
                page + PAGE_SIZE
            };
        }
    }

    /// The CPU address a GPU write of `bytes` to the sparse page at
    /// `address` lands at: a backed block's memory, or new memory when the
    /// block is unbacked and the bytes are not all zero. `None` drops the
    /// write, as for any sparse page.
    pub(super) fn back_write(&self, address: u64, bytes: &[u8]) -> Option<u64> {
        if !self.table.blocks.has_regions() {
            return None;
        }
        let nonzero = bytes.iter().any(|&byte| byte != 0);
        match self.back_block(address, nonzero).0 {
            Backing::Memory(cpu) => Some(cpu),
            Backing::Outside | Backing::Dropped => None,
        }
    }

    /// Backs the block holding the sparse page at `address` when `allocate`
    /// is set and it has no memory yet. Returns what the block holds and
    /// where the block ends.
    ///
    /// The backer runs without the state lock, since it takes the process
    /// memory's lock: a writer that finds the block unbacked allocates, then
    /// retakes the lock and keeps its memory only if the block is still
    /// unbacked, releasing it otherwise. A second writer racing the first
    /// therefore uses the first one's memory and never drops its write.
    fn back_block(&self, address: u64, allocate: bool) -> (Backing, u64) {
        let (at, backer) = {
            let mut state = self.table.blocks.state.lock().unwrap();
            let Some((region, at)) = state.find(address) else {
                return (Backing::Outside, address + PAGE_SIZE);
            };
            match region.blocks[at.index] {
                Block::Backed(cpu) => {
                    let end = at.start + at.size;
                    return (Backing::Memory(cpu + (address - at.start)), end);
                }
                Block::Unbacked if allocate => (at, region.backer.clone()),
                Block::Unbacked | Block::Failed => {
                    return (Backing::Dropped, at.start + at.size);
                }
            }
        };
        let end = at.start + at.size;
        let memory = backer.back(at.size);
        let release = |memory: Option<u64>| {
            if let Some(cpu) = memory {
                backer.release(cpu, at.size);
            }
        };
        let mut state = self.table.blocks.state.lock().unwrap();
        let Some((region, _)) = state.find(address) else {
            // The region's first tile ended its backing meanwhile; its pages
            // follow the plain sparse rules from now on.
            release(memory);
            return (Backing::Dropped, end);
        };
        match region.blocks[at.index] {
            Block::Backed(cpu) => {
                release(memory);
                return (Backing::Memory(cpu + (address - at.start)), end);
            }
            Block::Failed => {
                release(memory);
                return (Backing::Dropped, end);
            }
            Block::Unbacked => {}
        }
        let Some(cpu) = memory else {
            region.blocks[at.index] = Block::Failed;
            if !std::mem::replace(&mut region.warned, true) {
                log::warn!(
                    target: "ServiceNv",
                    "Sparse region at {:#x}: no memory for a block; GPU writes to its unbacked blocks are dropped",
                    at.start
                );
            }
            return (Backing::Dropped, end);
        };
        if self.prepare_leaves(at.start, end).is_err() {
            // The memory goes back unused; the block stays sparse.
            region.blocks[at.index] = Block::Failed;
            release(Some(cpu));
            return (Backing::Dropped, end);
        }
        self.store_block(at.start, at.size, cpu);
        region.blocks[at.index] = Block::Backed(cpu);
        state.pending.push(at.start..end);
        self.table.blocks.pending.store(true, Ordering::Release);
        // Translations the address space caches for buffers drop the
        // block's holes now; the caches hear of it at the next publication.
        self.virtual_ranges.enqueue_unmap(at.start, at.size);
        (Backing::Memory(cpu + (address - at.start)), end)
    }

    /// Points the sparse pages of a block at its memory. Each entry is one
    /// `Release` store of the whole entry, which readers load with `Acquire`,
    /// so a reader sees `SPARSE` or the address, and with the address the
    /// zeroed memory under it.
    fn store_block(&self, start: u64, size: u64, cpu: u64) {
        for offset in (0..size).step_by(PAGE_SIZE as usize) {
            let page = ((start + offset) / PAGE_SIZE) as usize;
            let leaf = self.table.leaves[page >> super::TABLE_BITS]
                .get()
                .expect("prepared leaf");
            let entry = &leaf[page & (super::TABLE_SIZE - 1)];
            debug_assert_eq!(entry.load(Ordering::Relaxed), SPARSE);
            entry.store(cpu + offset, Ordering::Release);
        }
        self.table.mark_dirty(start, start + size);
        self.table.revision.fetch_add(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhysicalMemory;
    use std::sync::atomic::AtomicU64;
    mod common {
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/common/mod.rs"));
    }

    /// Hands out the process pages from `next`, one block at a time.
    struct Pages(AtomicU64);
    impl SparseBacker for Pages {
        fn back(&self, size: u64) -> Option<u64> {
            Some(self.0.fetch_add(size, Ordering::Relaxed))
        }
        fn release(&self, _: u64, _: u64) {}
    }

    /// A buffer the GPU writes gets its blocks' memory before the buffer
    /// cache translates its range, and a translation cached before then
    /// loses its hole, so the buffer keeps its data in guest memory.
    #[test]
    fn written_buffers_back_their_blocks_before_translation() {
        const REGION: u64 = 1 << 30;
        let (memory, cpu) = common::process(SPARSE_BLOCK_SIZE / PAGE_SIZE);
        let physical = PhysicalMemory::new(memory.retained_owner());
        let mut maps = GpuAddressSpace::new(physical, crate::GpuArchitecture::Maxwell);
        let pages = Arc::new(Pages(AtomicU64::new(cpu)));
        maps.reserve_backed_sparse(REGION, 2 * SPARSE_BLOCK_SIZE, pages.clone())
            .unwrap();
        let buffer = REGION + SPARSE_BLOCK_SIZE + PAGE_SIZE;
        let (_, before) = maps.cached_buffer_range(buffer, PAGE_SIZE).unwrap();
        assert!(before.is_unmapped());

        let live = maps.read_view();
        live.back_for_write(buffer, PAGE_SIZE);
        let (_, after) = live.cached_buffer_range(buffer, PAGE_SIZE).unwrap();
        assert_eq!(after.sub_range(0).address, cpu + PAGE_SIZE);
        assert!(live.has_pending_backings());
        maps.publish_backings();
        assert!(!live.has_pending_backings());
        assert_eq!(
            maps.end_sparse_backing(REGION),
            [BackedBlock {
                address: REGION + SPARSE_BLOCK_SIZE,
                size: SPARSE_BLOCK_SIZE,
                cpu,
            }]
        );
    }
}
